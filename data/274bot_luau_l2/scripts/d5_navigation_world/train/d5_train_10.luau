--!nonstrict
manifest {
    apiVersion = 2,
    name = "Lumbridge Courtyard Patrol",
    version = "1.0.0",
    author = "274bot",
    description = "Walks a sequence of waypoints using exact walk.to when walkable or walk.near fallback.",
    category = "Navigation",
    tags = { "patrol", "waypoints", "walkable" },
    settings = {
        allowTeleports = {
            type = "boolean",
            default = false,
            label = "Allow teleports",
        },
    },
    capabilities = {},
}

local WAYPOINTS = {
    { label = "Gate", x = 3226, z = 3219, level = 0 },
    { label = "Fountain", x = 3222, z = 3218, level = 0 },
    { label = "Anvil lane", x = 3219, z = 3219, level = 0 },
}

return {
    tick = function(api: Api)
        local opts = { allow_teleports = api.settings.bool("allowTeleports", false) }
        for _, wp in ipairs(WAYPOINTS) do
            local res
            if api.walkable(wp.x, wp.z, wp.level) then
                res = api.walk.to(wp.x, wp.z, wp.level, opts)
            else
                res = api.walk.near(wp.x, wp.z, wp.level, 1, opts)
            end
            local cx, cz = api.status.tile()
            api.log(
                "leg=" .. wp.label,
                "ok=" .. tostring(res.ok),
                "no_path=" .. tostring(res.no_path == true),
                "pos=" .. tostring(cx or 0) .. "," .. tostring(cz or 0)
            )
            if res.failed then
                api.stop("patrol aborted at " .. wp.label)
            end
        end
        api.stop("patrol lap finished")
    end,
}
