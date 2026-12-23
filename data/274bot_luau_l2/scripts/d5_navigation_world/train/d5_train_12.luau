--!nonstrict
manifest {
    apiVersion = 2,
    name = "Bank-Fetch Route Gatekeeper",
    version = "1.0.0",
    author = "274bot",
    description = "Routes long-haul travel with bank-fetch inspection and nearest-bank fallback.",
    category = "Navigation",
    tags = { "routing", "bank-fetch", "teleports" },
    settings = {
        allowBankFetch = {
            type = "boolean",
            default = true,
            label = "Allow planner bank fetch",
        },
        preBankAlways = {
            type = "boolean",
            default = false,
            label = "Always touch nearest bank first",
        },
    },
    capabilities = {},
}

local FALADOR_PARK = { x = 2999, z = 3383, level = 0 }

return {
    tick = function(api: Api)
        local x, z, level = api.status.tile()
        if not x or not z or not level then
            api.wait()
            return
        end

        local bankFetch = api.settings.bool("allowBankFetch", true)
        api.route.inspect({ x = x, z = z, level = level }, FALADOR_PARK, {
            allow_teleports = true,
            allow_bank_fetch = bankFetch,
            max_expansions = 6000,
        })
        api.wait()

        local plan = api.route.result()
        if not plan or not plan.ok then
            api.log("planner failed; falling back to nearest bank")
            api.walk.nearestBank()
            api.wait()
            api.stop("fallback bank walk queued")
        end

        if plan.bank_planned or api.settings.bool("preBankAlways", false) then
            api.log("bank fetch planned; queuing nearest bank")
            api.walk.nearestBank()
            api.wait()
        end

        local res = api.walk.to(FALADOR_PARK.x, FALADOR_PARK.z, FALADOR_PARK.level, {
            allow_teleports = true,
            allow_bank_fetch = bankFetch,
        })
        api.stop(res.ok and "arrived at Falador Park" or "route walk failed")
    end,

    onPaint = function(ctx: PaintContext)
        local plan = api.route.result()
        ctx.fillStyle = "rgba(20, 18, 28, 0.85)"
        ctx:fillRect(10, 10, 240, 48)
        ctx.fillStyle = "#b3e5fc"
        ctx.font = "12px monospace"
        if plan then
            ctx:fillText("Route ok=" .. tostring(plan.ok) .. " ticks=" .. tostring(plan.ticks), 18, 28)
            ctx:fillText("Hops=" .. tostring(#plan.hops) .. " bankFetch=" .. tostring(plan.bank_planned), 18, 46)
        else
            ctx:fillText("Route: awaiting inspect", 18, 32)
        end
    end,
}
