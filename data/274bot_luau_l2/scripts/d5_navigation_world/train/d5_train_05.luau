--!nonstrict
manifest {
    apiVersion = 2,
    name = "Wilderness Avoid Router",
    version = "1.1.0",
    author = "274bot",
    description = "Inspects a Wilderness path around a hazard box and walks with danger flags enabled.",
    category = "Navigation",
    tags = { "wilderness", "avoid", "routing", "danger-zones" },
    settings = {
        allowDanger = {
            type = "boolean",
            default = true,
            label = "Allow danger zones",
        },
        maxExpansions = {
            type = "number",
            default = 4000,
            min = 500,
            max = 20000,
            label = "Max route expansions",
        },
    },
    capabilities = {},
}

local WILDY_CAMP = { x = 3128, z = 3558, level = 0 }
local HAZARD_RECTS = {
    { minX = 3100, maxX = 3112, minZ = 3530, maxZ = 3544, level = 0 },
}

return {
    tick = function(api: Api)
        local x, z, level = api.status.tile()
        if not x or not z or not level then
            api.wait()
            return
        end

        local maxExp = math.floor(api.settings.num("maxExpansions", 4000))
        local dangerOk = api.settings.bool("allowDanger", true)

        api.route.inspect({ x = x, z = z, level = level }, WILDY_CAMP, {
            allow_wilderness = true,
            allow_teleports = false,
            avoid = HAZARD_RECTS,
            max_expansions = maxExp,
        })
        api.wait()

        local res = api.route.result()
        if not res or not res.ok then
            api.stop("wildy route refused: " .. (res and res.reason or "missing"))
        end

        api.log(
            "wildy route verified",
            "ticks=" .. tostring(res.ticks),
            "bank_planned=" .. tostring(res.bank_planned)
        )
        local w = api.walk.to(WILDY_CAMP.x, WILDY_CAMP.z, WILDY_CAMP.level, {
            allow_wilderness = true,
            allowDangerZones = dangerOk,
        })
        if w.no_path or w.blocked then
            api.stop("wilderness walk blocked")
        end
        api.stop("reached wilderness camp")
    end,
}
