--!nonstrict
manifest {
    apiVersion = 2,
    name = "Varrock Route Scout",
    version = "1.0.0",
    author = "274bot",
    description = "Inspects a teleport-enabled route to Varrock Square and walks there if viable.",
    category = "Navigation",
    tags = { "navigation", "routing", "varrock" },
    settings = {
        useTeleports = {
            type = "boolean",
            default = true,
            label = "Allow teleports",
        },
    },
    capabilities = {},
}

local VARROCK_SQUARE = { x = 3212, z = 3428, level = 0 }

return {
    tick = function(api: Api)
        local x, z, level = api.status.tile()
        if not x or not z or not level then
            api.wait()
            return
        end

        local allowTp = api.settings.bool("useTeleports", true)
        api.route.inspect(
            { x = x, z = z, level = level },
            VARROCK_SQUARE,
            { allow_teleports = allowTp }
        )
        api.wait()

        local plan = api.route.result()
        if not plan or not plan.ok then
            local why = plan and plan.reason or "no route result"
            api.stop("route failed: " .. why)
        end

        api.log("route ok", "ticks=" .. tostring(plan.ticks), "hops=" .. tostring(#plan.hops))
        local walked = api.walk.to(VARROCK_SQUARE.x, VARROCK_SQUARE.z, VARROCK_SQUARE.level, {
            allow_teleports = allowTp,
        })
        if walked.failed then
            api.stop("walk failed")
        end
        api.stop("arrived at Varrock Square")
    end,
}
